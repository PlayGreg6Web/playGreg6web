#pragma once

// Reader epochs: when a retired guest-memory frame may be reused (#2419, docs/XMEM_REMAP.md
// "Reusing retired frames").
//
// Lifted code reads window memory through a delta it loads from __playgta6_window_table right
// before the access. When XMem relocates a run it copies the bytes to new frames, publishes the new
// deltas and retires the old frames: a thread that loaded an old delta just before the switch may
// still read the old frame, for as long as it is descheduled. A retired frame may only take other
// bytes once no thread can still hold a delta to it.
//
// Lifted code never keeps a delta across a call (every call and every guest store reloads it,
// recomp/src/lift/memory.rs), so a guest thread holds no delta at the moment it calls into the
// runtime. A thread running guest code is online (GuestCodeScope, held by call_guest) and publishes
// the global epoch it has seen at such points (quiesce(): every import call through
// __playgta6_indirect_call). It is offline, holding nothing, while parked in a blocking wait
// (OfflineScope, entered by guest_window::ScopedSuspendWritePins) and outside guest code. XMem
// stamps a retirement with advance() after it published the new deltas; the retirement is safe
// once every other online thread has published an epoch at or above the stamp.
//
// Host code inside an import must therefore not keep a translated window pointer across a blocking
// wait or a call back into guest code (keep the guest VA and translate again, or hold a WritePin).
//
// Cost: quiesce() is a thread-local load, an atomic load and, when the epoch moved, one store.
// Registration (first GuestCodeScope of a thread) claims one of kMaxThreads slots; a thread that
// finds none is untracked and, while online, makes no retirement safe (the caller's time fallback
// still applies).

#include <cstdint>
#include <mutex>

namespace playgta6::os::reader_epochs {

inline constexpr uint32_t kMaxThreads = 512;

// Bumps the global epoch after new deltas were published and returns the new value: the stamp of
// the retirements made before the publish.
uint64_t advance() noexcept;

// Publishes the global epoch for the calling thread when it is online (no-op otherwise). Call only
// where the thread holds no window delta or translated window pointer.
void quiesce() noexcept;

// The oldest epoch other online threads may still read under, for one reclaim pass.
struct Horizon {
    uint64_t epoch = UINT64_MAX;  // min published epoch of other online threads (none: UINT64_MAX)
    uint32_t lagging_slot = 0;    // slot index + 1 of the thread holding `epoch` (0: none)
};
// The calling thread is left out: it is inside the runtime and holds no delta.
Horizon horizon() noexcept;
inline bool safe(const Horizon& h, uint64_t stamp) noexcept {
    return stamp != 0 && stamp <= h.epoch;
}

// State of wait_past() across calls.
struct PastWait {
    uint64_t waits = 0;  // bounded waits started
    uint64_t hits = 0;   // ... that ended with every reader past the stamp
    // Last reader a wait timed out on: no new wait while it has not moved.
    uint32_t stuck_slot = 0;
    uint64_t stuck_epoch = 0;
};
// Waits up to timeout_us for every other online thread to pass `stamp` (a running thread passes
// one at its next import call, usually within microseconds). Returns true when they did. A reader
// a wait timed out on gets no new wait until it publishes another epoch, so a thread in long host
// work (or blocked on the caller's lock) costs one wait, not one per call.
// Parks on an epoch-advance futex/cv (no busy yield() spin on Emscripten) and wakes immediately
// when any online reader calls quiesce() or enters OfflineScope / leaves guest code.
bool wait_past(PastWait& w, uint64_t stamp, uint64_t timeout_us) noexcept;

// Lock-dropping variants of wait_past() for callers holding a mutex (such as XMemState::mutex).
// Checks horizon() under `lock` first; only unlocks `lock` (and enters OfflineScope so other
// waiters cannot stall on the caller) when a wait is actually needed, and always re-acquires
// `lock` before returning.
bool wait_past_unlocked(PastWait& w,
                        uint64_t target_epoch,
                        std::unique_lock<std::mutex>& lock,
                        uint32_t max_wait_us) noexcept;
bool wait_past_unlocked(uint64_t target_epoch,
                        std::unique_lock<std::mutex>& lock,
                        uint32_t max_wait_us) noexcept;

// Marks the calling thread online for the scope (nests; restores the previous state).
class GuestCodeScope {
public:
    GuestCodeScope() noexcept;
    ~GuestCodeScope() noexcept;
    GuestCodeScope(const GuestCodeScope&) = delete;
    GuestCodeScope& operator=(const GuestCodeScope&) = delete;

private:
    bool entered_ = false;
};

// Marks the calling thread offline for the scope when it is online (a blocking wait), immediately
// waking any active wait_past / wait_past_unlocked waiters.
class OfflineScope {
public:
    OfflineScope() noexcept;
    ~OfflineScope() noexcept;
    OfflineScope(const OfflineScope&) = delete;
    OfflineScope& operator=(const OfflineScope&) = delete;

private:
    bool left_ = false;
};

struct Stats {
    uint64_t epoch = 0;
    uint32_t registered = 0;       // slots claimed so far (high water)
    uint32_t untracked_online = 0;
    uint64_t progress_notifies = 0;  // waiter wake notifications issued on epoch advance / offline
};
Stats stats() noexcept;

}  // namespace playgta6::os::reader_epochs
