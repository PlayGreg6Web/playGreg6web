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

// Marks the calling thread offline for the scope when it is online (a blocking wait).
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
    uint32_t registered = 0;      // slots claimed so far (high water)
    uint32_t untracked_online = 0;
};
Stats stats() noexcept;

}  // namespace playgta6::os::reader_epochs
