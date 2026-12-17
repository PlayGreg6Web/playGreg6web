#pragma once

// Purge-delay governor for the host allocator (#2419). mimalloc 2.x purges a freed span of a thread's segment
// only when that same thread next touches the segment (`purge_expire` is checked on the owner's own page
// operations and collects), so a thread that frees a Tint / DXC / Dawn compile's memory and then goes quiet
// holds that commit until it allocates again; a `mi_collect(true)` from another thread cannot reach it. A
// purge delay of 0 decommits at the free instead. The cost is a commit per reused span, so the governor
// keeps the delay at 0 only while compiles run (the compile gate's enter / leave) and returns to the normal
// delay when the last one ends. Header only and allocator-free so the policy is unit-testable.

#include <atomic>
#include <cstdint>
#include <cstring>

namespace playgta6::os {

enum class PurgeMode : uint8_t {
    kOff = 0,     // the allocator's default delay, always
    kBurst = 1,   // delay 0 while at least one compile is in flight
    kAlways = 2,  // delay 0 for the whole run (upper bound of what purging can give back; costs frame time)
};

// PG6_MI_PURGE: unset / "" / "1" / "burst" -> kBurst (default: gentle compile-burst purge),
// "0" / "off" -> kOff, "always" -> kAlways; anything else is off.
inline PurgeMode parse_purge_mode(const char* s) {
    if (s == nullptr || *s == '\0') return PurgeMode::kBurst;
    if (std::strcmp(s, "1") == 0 || std::strcmp(s, "burst") == 0) return PurgeMode::kBurst;
    if (std::strcmp(s, "always") == 0) return PurgeMode::kAlways;
    return PurgeMode::kOff;
}

inline const char* purge_mode_name(PurgeMode m) {
    switch (m) {
        case PurgeMode::kBurst: return "burst";
        case PurgeMode::kAlways: return "always";
        default: return "off";
    }
}

class PurgeDelayGovernor {
public:
    using ApplyFn = void (*)(long delay_ms);

    PurgeDelayGovernor(PurgeMode mode, long normal_delay_ms, ApplyFn apply)
        : mode_(mode), normal_(normal_delay_ms), apply_(apply) {}

    // Called once at start-up (kAlways drops the delay for good).
    void start() {
        if (mode_ == PurgeMode::kAlways) apply_(0);
    }

    // A compile starts / ends (any thread). Unbalanced ends are ignored.
    void enter() {
        if (mode_ != PurgeMode::kBurst) return;
        if (active_.fetch_add(1, std::memory_order_acq_rel) == 0) settle();
    }
    void leave() {
        if (mode_ != PurgeMode::kBurst) return;
        int64_t n = active_.load(std::memory_order_acquire);
        do {
            if (n <= 0) return;
        } while (!active_.compare_exchange_weak(n, n - 1, std::memory_order_acq_rel));
        if (n == 1) settle();
    }
    // The compiles' device is gone and their completions never arrive.
    void reset() {
        if (mode_ != PurgeMode::kBurst) return;
        active_.store(0, std::memory_order_release);
        settle();
    }

    PurgeMode mode() const { return mode_; }
    int64_t active() const { return active_.load(std::memory_order_acquire); }
    uint64_t transitions() const { return transitions_.load(std::memory_order_relaxed); }

private:
    long wanted() const { return active_.load(std::memory_order_acquire) > 0 ? 0 : normal_; }

    // Applies the delay the current count calls for; a concurrent enter / leave that changed the answer
    // while this one was applying is re-applied, so the last writer always matches the count.
    void settle() {
        long want = wanted();
        for (;;) {
            apply_(want);
            transitions_.fetch_add(1, std::memory_order_relaxed);
            const long now = wanted();
            if (now == want) return;
            want = now;
        }
    }

    PurgeMode mode_;
    long normal_;
    ApplyFn apply_;
    std::atomic<int64_t> active_{0};
    std::atomic<uint64_t> transitions_{0};
};

}  // namespace playgta6::os
